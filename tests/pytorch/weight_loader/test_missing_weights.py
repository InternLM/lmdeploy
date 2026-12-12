# Copyright (c) OpenMMLab. All rights reserved.
"""Regression tests for missing checkpoint weight detection (#5262)."""
import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import LlamaConfig, Qwen2Config

from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend
from lmdeploy.pytorch.model_inputs import StepContextManager
from lmdeploy.pytorch.models.llama import LlamaForCausalLM
from lmdeploy.pytorch.models.patch import BuildModelContext, build_model_context
from lmdeploy.pytorch.models.qwen2 import Qwen2ForCausalLM
from lmdeploy.pytorch.nn.linear.blocked_fp8 import MergedBlockedF8Linear
from lmdeploy.pytorch.nn.moe.default import LinearWeights
from lmdeploy.pytorch.weight_loader.model_weight_loader import (
    ModelWeightLoader,
    load_model_weights,
    load_weight,
)
from lmdeploy.utils import get_runai_s3_endpoint


class _DummyOpImpl:

    @staticmethod
    def update_weights(*args):
        return args[0] if len(args) == 1 else args


class _CPUOpsBackend(DefaultOpsBackend):

    @classmethod
    def build_op(cls, spec, *, enable_deterministic=False):
        try:
            return super().build_op(spec, enable_deterministic=enable_deterministic)
        except RuntimeError:
            return _DummyOpImpl()


@pytest.fixture
def cpu_backend():
    with patch('lmdeploy.pytorch.backends.selector._get_backend', return_value=_CPUOpsBackend):
        yield


def _qwen2_checkpoint(tie_word_embeddings: bool = True) -> tuple[Qwen2Config, dict[str, torch.Tensor]]:
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
    )
    h, inter, vocab = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    tensors = {
        'model.embed_tokens.weight': torch.full((vocab, h), 0.125),
        'model.norm.weight': torch.ones(h),
        'model.layers.0.input_layernorm.weight': torch.ones(h),
        'model.layers.0.post_attention_layernorm.weight': torch.ones(h),
        'model.layers.0.self_attn.q_proj.weight': torch.full((h, h), 0.25),
        'model.layers.0.self_attn.q_proj.bias': torch.zeros(h),
        'model.layers.0.self_attn.k_proj.weight': torch.full((h, h), 0.5),
        'model.layers.0.self_attn.k_proj.bias': torch.zeros(h),
        'model.layers.0.self_attn.v_proj.weight': torch.full((h, h), 0.75),
        'model.layers.0.self_attn.v_proj.bias': torch.zeros(h),
        'model.layers.0.self_attn.o_proj.weight': torch.full((h, h), 0.125),
        'model.layers.0.mlp.gate_proj.weight': torch.full((inter, h), 1.5),
        'model.layers.0.mlp.up_proj.weight': torch.full((inter, h), 2.5),
        'model.layers.0.mlp.down_proj.weight': torch.full((h, inter), 0.5),
    }
    if not tie_word_embeddings:
        tensors['lm_head.weight'] = torch.full((vocab, h), 0.375)
    return cfg, tensors


def _llama_checkpoint(tie_word_embeddings: bool = False) -> tuple[LlamaConfig, dict[str, torch.Tensor]]:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tie_word_embeddings,
    )
    h, inter, vocab = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    tensors = {
        'model.embed_tokens.weight': torch.full((vocab, h), 0.125),
        'model.norm.weight': torch.ones(h),
        'model.layers.0.input_layernorm.weight': torch.ones(h),
        'model.layers.0.post_attention_layernorm.weight': torch.ones(h),
        'model.layers.0.self_attn.q_proj.weight': torch.full((h, h), 0.25),
        'model.layers.0.self_attn.k_proj.weight': torch.full((h, h), 0.5),
        'model.layers.0.self_attn.v_proj.weight': torch.full((h, h), 0.75),
        'model.layers.0.self_attn.o_proj.weight': torch.full((h, h), 0.125),
        'model.layers.0.mlp.gate_proj.weight': torch.full((inter, h), 1.5),
        'model.layers.0.mlp.up_proj.weight': torch.full((inter, h), 2.5),
        'model.layers.0.mlp.down_proj.weight': torch.full((h, inter), 0.5),
    }
    if not tie_word_embeddings:
        tensors['lm_head.weight'] = torch.full((vocab, h), 0.375)
    return cfg, tensors


def test_clean_tied_and_untied_checkpoints_load_without_error(tmp_path, cpu_backend):
    q_dir = tmp_path / 'qwen2_tied'
    q_dir.mkdir()
    q_cfg, q_tensors = _qwen2_checkpoint(tie_word_embeddings=True)
    save_file(q_tensors, str(q_dir / 'model.safetensors'))

    with build_model_context(BuildModelContext(tie_word_embeddings=True)):
        q_model = Qwen2ForCausalLM(q_cfg, StepContextManager(), dtype=torch.float32, device=torch.device('cpu'))
        load_model_weights(q_model, str(q_dir), device=torch.device('cpu'))
    torch.testing.assert_close(q_model.lm_head.weight, q_model.model.embed_tokens.weight)

    l_dir = tmp_path / 'llama_untied'
    l_dir.mkdir()
    l_cfg, l_tensors = _llama_checkpoint(tie_word_embeddings=False)
    save_file(l_tensors, str(l_dir / 'model.safetensors'))

    with build_model_context(BuildModelContext(tie_word_embeddings=False)):
        l_model = LlamaForCausalLM(l_cfg, StepContextManager(), dtype=torch.float32, device=torch.device('cpu'))
        load_model_weights(l_model, str(l_dir), device=torch.device('cpu'))


@pytest.mark.parametrize('deleted_key', [
    'model.layers.0.mlp.up_proj.weight',
    'model.layers.0.self_attn.k_proj.bias',
    'model.layers.0.input_layernorm.weight',
])
def test_missing_qwen2_fused_or_standalone_tensor_raises(tmp_path, cpu_backend, deleted_key):
    cfg, tensors = _qwen2_checkpoint(tie_word_embeddings=True)
    del tensors[deleted_key]
    save_file(tensors, str(tmp_path / 'model.safetensors'))

    with build_model_context(BuildModelContext(tie_word_embeddings=True)):
        model = Qwen2ForCausalLM(cfg, StepContextManager(), dtype=torch.float32, device=torch.device('cpu'))
        with pytest.raises(ValueError, match=deleted_key.replace('.', r'\.')):
            load_model_weights(model, str(tmp_path), device=torch.device('cpu'))


def test_missing_untied_lm_head_raises(tmp_path, cpu_backend):
    cfg, tensors = _llama_checkpoint(tie_word_embeddings=False)
    del tensors['lm_head.weight']
    save_file(tensors, str(tmp_path / 'model.safetensors'))

    with build_model_context(BuildModelContext(tie_word_embeddings=False)):
        model = LlamaForCausalLM(cfg, StepContextManager(), dtype=torch.float32, device=torch.device('cpu'))
        with pytest.raises(ValueError, match=r'lm_head\.weight'):
            load_model_weights(model, str(tmp_path), device=torch.device('cpu'))


def test_strict_false_logs_warning_instead_of_raising(tmp_path, cpu_backend, caplog):
    cfg, tensors = _qwen2_checkpoint(tie_word_embeddings=True)
    del tensors['model.layers.0.mlp.up_proj.weight']
    save_file(tensors, str(tmp_path / 'model.safetensors'))

    with build_model_context(BuildModelContext(tie_word_embeddings=True)):
        model = Qwen2ForCausalLM(cfg, StepContextManager(), dtype=torch.float32, device=torch.device('cpu'))
        with caplog.at_level(logging.WARNING, logger='lmdeploy'):
            load_model_weights(model, str(tmp_path), device=torch.device('cpu'), strict=False)
    assert any('model.layers.0.mlp.up_proj.weight' in rec.message for rec in caplog.records)


def test_sharded_safetensors_validates_after_all_shards(tmp_path, cpu_backend):
    cfg, tensors = _qwen2_checkpoint(tie_word_embeddings=True)
    keys = list(tensors)
    mid = len(keys) // 2
    shard1 = {k: tensors[k] for k in keys[:mid]}
    shard2 = {k: tensors[k] for k in keys[mid:]}
    save_file(shard1, str(tmp_path / 'model-00001-of-00002.safetensors'))
    save_file(shard2, str(tmp_path / 'model-00002-of-00002.safetensors'))
    weight_map = {k: 'model-00001-of-00002.safetensors' for k in shard1}
    weight_map.update({k: 'model-00002-of-00002.safetensors' for k in shard2})
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))

    with build_model_context(BuildModelContext(tie_word_embeddings=True)):
        model = Qwen2ForCausalLM(cfg, StepContextManager(), dtype=torch.float32, device=torch.device('cpu'))
        load_model_weights(model, str(tmp_path), device=torch.device('cpu'))

    missing_key = 'model.layers.0.mlp.up_proj.weight'
    del shard2[missing_key]
    del weight_map[missing_key]
    save_file(shard2, str(tmp_path / 'model-00002-of-00002.safetensors'))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))

    with build_model_context(BuildModelContext(tie_word_embeddings=True)):
        model_mut = Qwen2ForCausalLM(cfg, StepContextManager(), dtype=torch.float32, device=torch.device('cpu'))
        with pytest.raises(ValueError, match=r'model\.layers\.0\.mlp\.up_proj\.weight'):
            load_model_weights(model_mut, str(tmp_path), device=torch.device('cpu'))


class _ToyMoEModel(nn.Module):

    def __init__(self, num_experts: int = 2, expert_list: list[int] | None = None):
        super().__init__()
        count = len(expert_list) if expert_list is not None else num_experts
        self.gate_up = LinearWeights(
            count,
            in_features=8,
            out_features=16,
            weight_type='gate_up',
            dtype=torch.float32,
            device=torch.device('cpu'),
            expert_list=expert_list,
        )
        self.down = LinearWeights(
            count,
            in_features=8,
            out_features=8,
            weight_type='down',
            dtype=torch.float32,
            device=torch.device('cpu'),
            expert_list=expert_list,
        )

    def load_weights(self, weights):
        for name, tensor in weights:
            _, eid_str, proj, _ = name.split('.')
            eid = int(eid_str)
            if proj == 'gate_proj':
                load_weight(self.gate_up.weight, tensor, expert_id=eid, shard_id='gate')
            elif proj == 'up_proj':
                load_weight(self.gate_up.weight, tensor, expert_id=eid, shard_id='up')
            elif proj == 'down_proj':
                load_weight(self.down.weight, tensor, expert_id=eid, shard_id='down')


def test_moe_expert_shard_completeness_tp_and_ep(tmp_path):
    full_tensors = {}
    for eid in (0, 1):
        full_tensors[f'experts.{eid}.gate_proj.weight'] = torch.ones(8, 8)
        full_tensors[f'experts.{eid}.up_proj.weight'] = torch.ones(8, 8)
        full_tensors[f'experts.{eid}.down_proj.weight'] = torch.ones(8, 8)

    full_dir = tmp_path / 'full'
    full_dir.mkdir()
    save_file(full_tensors, str(full_dir / 'model.safetensors'))
    ModelWeightLoader(str(full_dir)).load_model_weights(_ToyMoEModel(num_experts=2))
    # EP rank owning only expert 1 should also validate cleanly even if expert 0 is absent.
    ep_only = {k: v for k, v in full_tensors.items() if k.startswith('experts.1.')}
    ep_dir = tmp_path / 'ep1'
    ep_dir.mkdir()
    save_file(ep_only, str(ep_dir / 'model.safetensors'))
    ModelWeightLoader(str(ep_dir)).load_model_weights(_ToyMoEModel(num_experts=2, expert_list=[1]))

    mut_tensors = dict(full_tensors)
    del mut_tensors['experts.1.up_proj.weight']
    mut_dir = tmp_path / 'missing_expert_up'
    mut_dir.mkdir()
    save_file(mut_tensors, str(mut_dir / 'model.safetensors'))
    with pytest.raises(ValueError, match=r'gate_up\.weight\[expert=1,shard=up\]'):
        ModelWeightLoader(str(mut_dir)).load_model_weights(_ToyMoEModel(num_experts=2))


class _ToyMergedBlockedFP8Model(nn.Module):

    packed_modules_mapping = {'gate_up_proj': ['gate_proj', 'up_proj']}

    def __init__(self):
        super().__init__()
        with build_model_context(BuildModelContext()):
            self.gate_up_proj = MergedBlockedF8Linear(
                in_features=128,
                all_out_features=[128, 128],
                bias=False,
                dtype=torch.bfloat16,
                device=torch.device('cpu'),
                is_tp=False,
            )

    def load_weights(self, weights):
        for name, tensor in weights:
            if name.startswith('gate_proj.'):
                attr = name.split('.', 1)[1]
                load_weight(getattr(self.gate_up_proj, attr), tensor, shard_id=0)
            elif name.startswith('up_proj.'):
                attr = name.split('.', 1)[1]
                load_weight(getattr(self.gate_up_proj, attr), tensor, shard_id=1)


def test_merged_blocked_fp8_online_and_prequantized_scales(tmp_path, cpu_backend):
    # 1. Online BF16 -> FP8 synthesizes weight_scale_inv for each shard without checkpoint scale keys.
    online_dir = tmp_path / 'online_bf16'
    online_dir.mkdir()
    save_file({
        'gate_proj.weight': torch.ones(128, 128, dtype=torch.bfloat16),
        'up_proj.weight': torch.full((128, 128), 2.0, dtype=torch.bfloat16),
    }, str(online_dir / 'model.safetensors'))
    ModelWeightLoader(str(online_dir)).load_model_weights(_ToyMergedBlockedFP8Model())

    # 2. Pre-quantized FP8 checkpoint missing up_proj.weight_scale_inv must raise.
    fp8_missing_scale_dir = tmp_path / 'fp8_missing_scale'
    fp8_missing_scale_dir.mkdir()
    save_file({
        'gate_proj.weight': torch.ones(128, 128, dtype=torch.float8_e4m3fn),
        'gate_proj.weight_scale_inv': torch.ones(1, 1, dtype=torch.float32),
        'up_proj.weight': torch.ones(128, 128, dtype=torch.float8_e4m3fn),
    }, str(fp8_missing_scale_dir / 'model.safetensors'))
    with pytest.raises(ValueError, match=r'up_proj\.weight_scale_inv'):
        ModelWeightLoader(str(fp8_missing_scale_dir)).load_model_weights(_ToyMergedBlockedFP8Model())


def test_dummy_and_mla_derived_parameters_are_skipped(tmp_path):
    class DeepseekV2BMM(nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(2, 4, 4), requires_grad=False)

    class DummyVision(nn.Module):

        def __init__(self):
            super().__init__()
            self._is_dummy_mod = True
            self.patch = nn.Parameter(torch.empty(4, 4), requires_grad=False)

    class ToyMLAWithVision(nn.Module):

        def __init__(self):
            super().__init__()
            self.vision = DummyVision()
            self.self_attn = nn.Module()
            self.self_attn.kv_b_proj = nn.Linear(4, 8, bias=False)
            self.self_attn.kc = DeepseekV2BMM()
            self.self_attn.vc = DeepseekV2BMM()

        def load_weights(self, weights):
            params = dict(self.named_parameters())
            for name, tensor in weights:
                load_weight(params[name], tensor)

    save_file({'self_attn.kv_b_proj.weight': torch.ones(8, 4)}, str(tmp_path / 'model.safetensors'))
    ModelWeightLoader(str(tmp_path)).load_model_weights(ToyMLAWithVision())


def test_runai_streamer_raises_value_error_on_missing_weight(tmp_path):
    model_uri = 's3://test-bucket/incomplete-model'
    (tmp_path / '.lmdeploy_runai_source.json').write_text(
        json.dumps({'model_uri': model_uri, 's3_endpoint': get_runai_s3_endpoint()}))

    class FakeStreamer:
        total_size = 16

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream_files(self, files, **kwargs):
            pass

        def get_tensors(self):
            yield 'a.weight', torch.ones(4)

    class TwoParamModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.a = nn.Module()
            self.a.weight = nn.Parameter(torch.empty(4), requires_grad=False)
            self.b = nn.Module()
            self.b.weight = nn.Parameter(torch.empty(4), requires_grad=False)

        def load_weights(self, weights):
            params = dict(self.named_parameters())
            for name, tensor in weights:
                load_weight(params[name], tensor)

    fake_runai = SimpleNamespace(SafetensorsStreamer=FakeStreamer)
    with patch.dict('sys.modules', {'runai_model_streamer': fake_runai}), patch(
            'lmdeploy.pytorch.weight_loader.model_weight_loader.get_runai_s3_credentials', return_value=None):
        with pytest.raises(ValueError, match=r'b\.weight'):
            ModelWeightLoader(str(tmp_path)).load_model_weights(TwoParamModel())
