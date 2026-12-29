# Copyright (c) OpenMMLab. All rights reserved.
"""Full-coverage check of checkpoint-engine IPC updates into an empty dense
Qwen3.5 and its MTP draft."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config
from transformers import Qwen3_5ForConditionalGeneration as HFQwen3_5

from lmdeploy.pytorch.model_inputs import StepContextManager
from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from lmdeploy.pytorch.models.qwen3_5_mtp import Qwen3_5MTPModel
from lmdeploy.pytorch.weight_loader.model_weight_loader import WeightCoverage


def _config():
    return Qwen3_5Config(
        vision_config=dict(depth=1, hidden_size=144, num_heads=2, out_hidden_size=64, intermediate_size=192,
                           num_position_embeddings=16, patch_size=2, temporal_patch_size=2),
        text_config=dict(hidden_size=64, vocab_size=32, num_hidden_layers=2, intermediate_size=128,
                         layer_types=['linear_attention', 'full_attention'], num_attention_heads=1,
                         num_key_value_heads=1, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=2,
                         linear_key_head_dim=16, linear_value_head_dim=16, attn_output_gate=True))


def _mtp_weights():
    """The 15 MTP tensors a Qwen3.5 checkpoint carries, in HF names."""
    torch.manual_seed(1)
    hidden, inter = 64, 128
    gate_q = hidden * 2  # attn_output_gate doubles the query projection
    shapes = {
        'mtp.layers.0.input_layernorm.weight': (hidden, ),
        'mtp.layers.0.post_attention_layernorm.weight': (hidden, ),
        'mtp.layers.0.mlp.down_proj.weight': (hidden, inter),
        'mtp.layers.0.mlp.gate_proj.weight': (inter, hidden),
        'mtp.layers.0.mlp.up_proj.weight': (inter, hidden),
        'mtp.layers.0.self_attn.k_norm.weight': (hidden, ),
        'mtp.layers.0.self_attn.k_proj.weight': (hidden, hidden),
        'mtp.layers.0.self_attn.o_proj.weight': (hidden, hidden),
        'mtp.layers.0.self_attn.q_norm.weight': (hidden, ),
        'mtp.layers.0.self_attn.q_proj.weight': (gate_q, hidden),
        'mtp.layers.0.self_attn.v_proj.weight': (hidden, hidden),
        'mtp.fc.weight': (hidden, hidden * 2),
        'mtp.norm.weight': (hidden, ),
        'mtp.pre_fc_norm_embedding.weight': (hidden, ),
        'mtp.pre_fc_norm_hidden.weight': (hidden, ),
    }
    return [(name, torch.randn(shape).to(torch.bfloat16)) for name, shape in shapes.items()]


@pytest.fixture(scope='module')
def hf_weights():
    """The full HF tensor stream XTuner publishes for an MTP-trained actor."""
    torch.manual_seed(0)
    weights = [(name, tensor.to(torch.bfloat16)) for name, tensor in HFQwen3_5(_config()).state_dict().items()]
    return weights + _mtp_weights()


def _model():
    return Qwen3_5ForConditionalGeneration(_config(), StepContextManager(), dtype=torch.bfloat16, device='cpu')


def _draft(target):
    config = _config()
    config.text_config.mtp_num_hidden_layers = 1
    draft = Qwen3_5MTPModel(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    # The draft reads the target's embedding table instead of loading a copy.
    draft.set_input_embeddings(target.get_input_embeddings())
    return draft


def _without(weights, *suffixes):
    return [(name, tensor) for name, tensor in weights if not name.endswith(suffixes)]


def _moe_draft(target, local_experts=None):
    """A Qwen3.5 MoE draft; ``local_experts`` stands in for its expert-parallel
    shard."""
    config = _config()
    config.text_config.mtp_num_hidden_layers = 1
    config.text_config.num_experts = 4
    config.text_config.num_experts_per_tok = 2
    config.text_config.moe_intermediate_size = 32
    config.text_config.shared_expert_intermediate_size = 32
    draft = Qwen3_5MTPModel(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    draft.set_input_embeddings(target.get_input_embeddings())
    if local_experts is not None:
        experts = draft.model.layers['0'].mlp.experts
        experts.expert_list = local_experts
        for part in (experts.gate_up, experts.down):
            part.expert_list = local_experts
            part.setup_weight_loader()
    return draft


def _moe_mtp_weights(num_experts=4):
    """XTuner splits the MoE draft's fused experts into per-expert HF
    tensors."""
    torch.manual_seed(2)
    shapes = {
        'mtp.layers.0.mlp.gate.weight': (num_experts, 64),
        'mtp.layers.0.mlp.shared_expert.gate_proj.weight': (32, 64),
        'mtp.layers.0.mlp.shared_expert.up_proj.weight': (32, 64),
        'mtp.layers.0.mlp.shared_expert.down_proj.weight': (64, 32),
        'mtp.layers.0.mlp.shared_expert_gate.weight': (1, 64),
    }
    for expert in range(num_experts):
        shapes.update({
            f'mtp.layers.0.mlp.experts.{expert}.gate_proj.weight': (32, 64),
            f'mtp.layers.0.mlp.experts.{expert}.up_proj.weight': (32, 64),
            f'mtp.layers.0.mlp.experts.{expert}.down_proj.weight': (64, 32),
        })
    dense = [(name, tensor) for name, tensor in _mtp_weights() if '.mlp.' not in name]
    return dense + [(name, torch.randn(shape).to(torch.bfloat16)) for name, shape in shapes.items()]


def _load(main, weights, draft=None):
    coverage = WeightCoverage(main, draft)
    with coverage.track():
        for i in range(0, len(weights), 7):
            bucket = weights[i:i + 7]
            main.load_weights(iter(bucket))
            if draft is not None:
                draft.load_weights(iter(bucket))
    coverage.check(rank=0)


@pytest.mark.parametrize('kind', ['dense', 'moe', 'ep'])
def test_missing_shards_cannot_be_replaced_by_duplicates(hf_weights, kind):
    main = _model()
    weights = [(name, t) for name, t in hf_weights if not name.startswith('mtp.')]
    if kind == 'dense':
        draft = _draft(main)
        weights += _mtp_weights()
    else:
        draft = _moe_draft(main, [1, 3] if kind == 'ep' else None)
        weights += _moe_mtp_weights()
    _load(main, weights, draft)
    for i, (name, _) in enumerate(weights):
        if kind != 'dense' and not name.startswith('mtp.'):
            continue
        incomplete = weights.copy()
        incomplete[i] = weights[i - 1]
        if kind == 'ep' and ('.experts.0.' in name or '.experts.2.' in name):
            _load(main, incomplete, draft)
        else:
            with pytest.raises(RuntimeError, match='unwritten'):
                _load(main, incomplete, draft)


def test_moe_shards_ignore_storage_padding_and_replicas():
    from lmdeploy.pytorch.nn.moe.default import LinearWeights

    padded = LinearWeights(4, 2, 2, 'down', torch.float32, 'cpu', logical_num_experts=2)
    replicated = LinearWeights(3, 2, 2, 'gate_up', torch.float32, 'cpu', expert_list=[1, 3, 1])
    assert padded.weight_shards() == ((0, 'down'), (1, 'down'))
    assert replicated.weight_shards() == ((1, 'gate'), (1, 'up'), (3, 'gate'), (3, 'up'))


def test_tied_head_never_excludes_the_embedding(hf_weights):
    config = _config()
    config.tie_word_embeddings = True
    model = Qwen3_5ForConditionalGeneration(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    weights = _without(hf_weights, 'lm_head.weight')
    for bound in (False, True):
        if bound:
            model.update_weights()
            assert model.lm_head.weight is model.get_input_embeddings().weight
        _load(model, weights)
        with pytest.raises(RuntimeError, match='embed_tokens.weight'):
            _load(model, _without(weights, 'embed_tokens.weight'))


def test_other_loaders_do_not_opt_in_by_inheritance():
    class OtherModel(Qwen3_5ForConditionalGeneration):
        pass

    class OtherDraft(Qwen3_5MTPModel):
        pass

    config = _config()
    config.text_config.mtp_num_hidden_layers = 1
    for cls in (OtherModel, OtherDraft):
        model = cls(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
        assert model.weight_coverage_exclusions() is None


def test_quantized_models_do_not_opt_in():
    main = _model()
    for model in (main, _draft(main)):
        model.ctx_mgr.build_ctx.quant_config.quant_method = 'fp8'
        assert model.weight_coverage_exclusions() is None


class TestIPCUpdate:
    """The agent's IPC path over a fake checkpoint-engine worker."""

    @staticmethod
    def _agent(model, need_full_load, draft=None):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
        from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.rank = 0
        agent.dist_config = SimpleNamespace(world_size=1)
        agent.dist_ctx = SimpleNamespace(rank=0, tp_group=SimpleNamespace(rank=0), cpu_group=object())
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
        agent.spec_agent._enabled = draft is not None
        agent.spec_agent.method = 'qwen3_5_mtp'
        agent.spec_agent.get_model = lambda: draft
        agent.memdecode_agent = None
        agent._checkpoint_engine_zmq_ctx = None
        agent.state = SimpleNamespace(is_sleeping=True)
        agent._weights_need_full_load = need_full_load

        agent.all_context = nullcontext
        agent.reset_graph_runner = lambda: None
        return agent

    @staticmethod
    def _update(monkeypatch, agent, weights):
        from lmdeploy.pytorch.engine.model_agent import agent as agent_module
        from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

        finalized = []

        def _worker(_ctx, _handle, device_id, *, run, post_hook):
            for i in range(0, len(weights), 5):
                run(weights[i:i + 5])
            if post_hook is not None:
                post_hook()

        modules = {
            'zmq': SimpleNamespace(Context=object),
            'checkpoint_engine.worker': SimpleNamespace(update_weights_from_ipc=_worker),
        }
        monkeypatch.setattr(agent_module.importlib, 'import_module', lambda name: modules[name])
        # Backend weight finalisation needs CUDA; its ordering is covered in test_model_agent.py.
        monkeypatch.setattr(agent_module, 'process_weights_after_loading', finalized.append)
        monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
        monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _device: SimpleNamespace(uuid='u'))
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        success, message = agent.update_weights_from_ipc(UpdateWeightsFromIPCRequest(zmq_handles={'GPU-u': 'ipc://x'}))
        return success, message, bool(finalized)

    def test_empty_model_rejects_an_incomplete_update(self, monkeypatch, hf_weights):
        agent = self._agent(_model(), need_full_load=True)
        success, message, finalized = self._update(monkeypatch, agent,
                                                   _without(hf_weights, 'layers.1.self_attn.v_proj.weight'))
        assert not success and not finalized
        assert "qkv_proj.weight['v']" in message
        assert agent._weights_need_full_load

    def test_empty_model_accepts_the_full_actor(self, monkeypatch, hf_weights):
        agent = self._agent(_model(), need_full_load=True)
        success, message, finalized = self._update(monkeypatch, agent, hf_weights)
        assert success and finalized, message
        assert not agent._weights_need_full_load

    def test_loaded_model_still_takes_partial_updates(self, monkeypatch, hf_weights):
        agent = self._agent(_model(), need_full_load=False)
        success, message, finalized = self._update(monkeypatch, agent,
                                                   [(n, t) for n, t in hf_weights if 'language_model' in n])
        assert success and finalized, message

    def test_empty_draft_rejects_an_incomplete_update(self, monkeypatch, hf_weights):
        model = _model()
        draft = _draft(model)
        agent = self._agent(model, need_full_load=True, draft=draft)
        success, message, finalized = self._update(monkeypatch, agent,
                                                   _without(hf_weights, 'mtp.layers.0.mlp.up_proj.weight'))
        assert not success and not finalized
        assert 'draft' in message and 'gate_up_proj.weight[1]' in message
        assert agent._weights_need_full_load

    def test_empty_draft_still_checks_the_target(self, monkeypatch, hf_weights):
        model = _model()
        agent = self._agent(model, need_full_load=True, draft=_draft(model))
        success, message, finalized = self._update(monkeypatch, agent,
                                                   _without(hf_weights, 'layers.1.self_attn.v_proj.weight'))
        assert not success and not finalized
        assert 'main' in message and "qkv_proj.weight['v']" in message

    def test_empty_draft_accepts_the_full_actor(self, monkeypatch, hf_weights):
        model = _model()
        draft = _draft(model)
        agent = self._agent(model, need_full_load=True, draft=draft)
        success, message, finalized = self._update(monkeypatch, agent, hf_weights)
        assert success and finalized, message
        assert not agent._weights_need_full_load
        published = dict(_mtp_weights())
        params = dict(draft.named_parameters())
        torch.testing.assert_close(params['model.layers.0.mlp.down_proj.weight'].data,
                                   published['mtp.layers.0.mlp.down_proj.weight'], rtol=0, atol=0)
        torch.testing.assert_close(params['model.fc.weight'].data, published['mtp.fc.weight'], rtol=0, atol=0)
        # q, k, v shards of the fused projection come from their own tensors.
        qkv = params['model.layers.0.self_attn.qkv_proj.weight'].data
        torch.testing.assert_close(qkv[128:192], published['mtp.layers.0.self_attn.k_proj.weight'], rtol=0, atol=0)
        torch.testing.assert_close(qkv[192:], published['mtp.layers.0.self_attn.v_proj.weight'], rtol=0, atol=0)

    def test_draft_loaded_from_disk_takes_partial_updates(self, monkeypatch, hf_weights):
        # An engine that loaded the checkpoint itself has both models populated;
        # the next publication may carry target tensors only.
        model = _model()
        agent = self._agent(model, need_full_load=False, draft=_draft(model))
        success, message, finalized = self._update(monkeypatch, agent,
                                                   [(n, t) for n, t in hf_weights if not n.startswith('mtp.')])
        assert success and finalized, message
